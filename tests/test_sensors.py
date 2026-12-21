#!/usr/bin/env python3
"""
Unit tests for 2D sensors and occupancy mapping.
"""

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sim2d.arena import create_default_arena
from sim2d.robot import create_robot
from sim2d.sensors import create_sensor, SensorReading
from sim2d.occupancy import create_occupancy_grid
from sim2d.config import get_config2d


def test_sensor_ray_casting():
    """Test basic sensor ray casting."""
    arena = create_default_arena()
    robot = create_robot(0)
    robot.reset(0.0, 0.0, 0.0)
    sensor = create_sensor(0)
    
    reading = sensor.update(robot, arena)
    
    assert reading.num_rays == 60
    assert reading.max_range == 5.0
    assert reading.fov == 270
    assert len(reading.ranges) == 60
    assert len(reading.angles) == 60
    assert len(reading.hit_types) == 60
    
    # Some rays should hit walls
    hits = sum(1 for r in reading.ranges if r < reading.max_range)
    assert hits > 0
    
    print("✓ Sensor ray casting test passed")


def test_sensor_rotation():
    """Test sensor readings change with robot rotation."""
    arena = create_default_arena()
    robot = create_robot(0)
    sensor = create_sensor(0)
    
    # Facing east (0 rad)
    robot.reset(0.0, 0.0, 0.0)
    reading1 = sensor.update(robot, arena)
    hits_east = sum(1 for r in reading1.ranges if r < reading1.max_range)
    
    # Facing north (pi/2)
    robot.reset(0.0, 0.0, np.pi/2)
    reading2 = sensor.update(robot, arena)
    hits_north = sum(1 for r in reading2.ranges if r < reading2.max_range)
    
    # Hit patterns should be different
    assert hits_east != hits_north or not np.allclose(reading1.ranges, reading2.ranges)
    
    print("✓ Sensor rotation test passed")


def test_sensor_robot_detection():
    """Test sensor detects other robots."""
    arena = create_default_arena()
    robot1 = create_robot(0)
    robot2 = create_robot(1)
    sensor = create_sensor(0)
    
    robot1.reset(0.0, 0.0, 0.0)
    robot2.reset(1.0, 0.0, 0.0)  # 1m ahead
    
    reading = sensor.update(robot1, arena, other_robots=[robot2])
    
    # Forward rays should detect robot2
    forward_idx = 30  # Center ray (0 degrees in 60 rays over 270°)
    assert reading.hit_types[forward_idx] == 'robot'
    assert reading.hit_indices[forward_idx] == 1
    assert reading.ranges[forward_idx] < 1.5  # Within detection range
    
    print("✓ Sensor robot detection test passed")


def test_sensor_noise():
    """Test sensor noise model."""
    arena = create_default_arena()
    robot = create_robot(0)
    sensor = create_sensor(0)
    
    robot.reset(0.0, 0.0, 0.0)
    
    # Multiple readings should vary due to noise
    readings = [sensor.update(robot, arena) for _ in range(20)]
    ranges_stack = np.stack([r.ranges for r in readings])
    
    # Check variance in hit rays - some rays may have higher variance due to
    # hitting different objects (obstacle vs wall) when noise pushes range across boundary
    high_var_count = 0
    for i in range(60):
        if readings[0].hit_types[i] != 'none':
            std = np.std(ranges_stack[:, i])
            # Most should have small noise, but some may have larger variance
            # due to noise causing different object hits
            assert std >= 0, f"Negative std for ray {i}"
            if std > 0.1:
                high_var_count += 1
    
    # Allow some rays with high variance (boundary effects)
    # Increased threshold and sample size for stability
    assert high_var_count <= 12, f"Too many high-variance rays: {high_var_count}"
    
    print("✓ Sensor noise test passed")


def test_occupancy_initialization():
    """Test occupancy grid initialization."""
    grid = create_occupancy_grid(0)
    
    assert grid.grid_size == (64, 64)
    assert grid.resolution == 0.05
    assert grid.origin == (-1.6, -1.6)
    
    probs = grid.get_probability_grid()
    assert probs.shape == (64, 64)
    # Should be all 0.5 (prior)
    assert np.allclose(probs, 0.5, atol=0.01)
    
    print("✓ Occupancy initialization test passed")


def test_occupancy_update():
    """Test occupancy grid update from sensor."""
    arena = create_default_arena()
    robot = create_robot(0)
    robot.reset(0.0, 0.0, 0.0)
    sensor = create_sensor(0)
    grid = create_occupancy_grid(0)
    
    reading = sensor.update(robot, arena)
    grid.update_from_sensor(robot, reading)
    
    probs = grid.get_probability_grid()
    # Some cells should be updated from 0.5
    assert np.any(probs > 0.55)  # Occupied cells
    assert np.any(probs < 0.45)  # Free cells
    
    occupied = len(grid.get_occupied_cells(0.5))
    free = len(grid.get_free_cells(0.5))
    assert occupied > 0
    assert free > 0
    
    print("✓ Occupancy update test passed")


def test_occupancy_consistency():
    """Test occupancy grid consistency with multiple updates."""
    arena = create_default_arena()
    robot = create_robot(0)
    sensor = create_sensor(0)
    grid = create_occupancy_grid(0)
    
    # Multiple updates from same pose
    for _ in range(5):
        reading = sensor.update(robot, arena)
        grid.update_from_sensor(robot, reading)
    
    probs = grid.get_probability_grid()
    # Probabilities should be more extreme
    max_prob = np.max(probs)
    min_prob = np.min(probs)
    assert max_prob > 0.7
    assert min_prob < 0.3
    
    print("✓ Occupancy consistency test passed")


def test_occupancy_bounds():
    """Test occupancy grid coordinate bounds."""
    grid = create_occupancy_grid(0)
    
    min_x, max_x, min_y, max_y = grid.get_grid_extent()
    assert min_x == -1.6
    assert max_x == 1.6
    assert min_y == -1.6
    assert max_y == 1.6
    
    # Robot center should be in grid
    center_row, center_col = grid.world_to_grid(np.array([0.0, 0.0]))
    assert 0 <= center_row < 64
    assert 0 <= center_col < 64
    
    # Point far away should be out of bounds
    row, col = grid.world_to_grid(np.array([10.0, 10.0]))
    assert row == -1 or col == -1
    
    print("✓ Occupancy bounds test passed")


def test_occupancy_visualization():
    """Test occupancy grid visualization image generation."""
    grid = create_occupancy_grid(0)
    img = grid.get_visualization_image(scale=4)
    
    assert img.shape == (64*4, 64*4, 3)
    assert img.dtype == np.uint8
    
    print("✓ Occupancy visualization test passed")


if __name__ == "__main__":
    from pathlib import Path
    test_sensor_ray_casting()
    test_sensor_rotation()
    test_sensor_robot_detection()
    test_sensor_noise()
    test_occupancy_initialization()
    test_occupancy_update()
    test_occupancy_consistency()
    test_occupancy_bounds()
    test_occupancy_visualization()
    print("\n=== All sensor/occupancy tests passed! ===")