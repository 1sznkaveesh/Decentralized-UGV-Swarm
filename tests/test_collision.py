#!/usr/bin/env python3
"""
Unit tests for 2D collision detection and physics.
"""

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sim2d.arena import Arena2D, Obstacle2D, ObstacleType, Wall2D
from sim2d.robot import Robot2D
from sim2d.physics import PhysicsEngine2D
from sim2d.config import get_config2d


def test_arena_bounds():
    """Test arena boundary detection."""
    arena = Arena2D()
    config = get_config2d().robot
    robot_radius = config.collision_radius
    
    # Inside arena
    assert arena.point_in_arena(np.array([0.0, 0.0]), robot_radius)
    assert not arena.point_collision(np.array([0.0, 0.0]), robot_radius)
    
    # Near wall
    assert arena.point_collision(np.array([4.95, 0.0]), robot_radius)
    assert arena.point_collision(np.array([-4.95, 0.0]), robot_radius)
    assert arena.point_collision(np.array([0.0, 4.95]), robot_radius)
    assert arena.point_collision(np.array([0.0, -4.95]), robot_radius)
    
    print("✓ Arena bounds test passed")


def test_obstacle_collision():
    """Test static obstacle collision detection."""
    arena = Arena2D()
    config = get_config2d().robot
    robot_radius = config.collision_radius
    
    # Obstacle at (2, 0) size 1x1 -> covers x in [1.5, 2.5], y in [-0.5, 0.5]
    assert arena.point_collision(np.array([2.0, 0.0]), robot_radius)
    assert arena.point_collision(np.array([1.6, 0.0]), robot_radius)
    # Robot at 1.4 with radius 0.15 -> rightmost at 1.55, obstacle starts at 1.5
    # So 1.4 still collides. Need to be further away.
    assert not arena.point_collision(np.array([1.3, 0.0]), robot_radius)
    
    print("✓ Obstacle collision test passed")


def test_wall_ray_casting():
    """Test ray casting against walls."""
    arena = Arena2D()
    
    # Ray from center - should hit obstacle at (2,0) first
    origin = np.array([0.0, 0.0])
    direction = np.array([1.0, 0.0])
    dist, hit_type, hit_idx = arena.ray_cast(origin, direction, 10.0)
    
    assert hit_type == 'obstacle'
    assert hit_idx == 0  # First obstacle at (2, 0)
    assert abs(dist - 1.5) < 0.01  # Distance to obstacle at x=1.5
    
    # Ray from center to north wall (no obstacles in the way)
    direction = np.array([0.0, 1.0])
    dist, hit_type, hit_idx = arena.ray_cast(origin, direction, 10.0)
    assert hit_type == 'wall'
    assert hit_idx == 0  # North wall
    assert abs(dist - 5.0) < 0.01
    
    # Ray from (-3, 0) east - obstacle at x=2 is in the way
    origin = np.array([-3.0, 0.0])
    direction = np.array([1.0, 0.0])
    dist, hit_type, hit_idx = arena.ray_cast(origin, direction, 10.0)
    # Obstacle at x=2 is in the way
    assert hit_type == 'obstacle'
    
    # Ray from (-3, 3) east - above obstacles, hits wall
    origin = np.array([-3.0, 3.0])
    direction = np.array([1.0, 0.0])
    dist, hit_type, hit_idx = arena.ray_cast(origin, direction, 10.0)
    assert hit_type == 'wall'
    assert hit_idx == 2  # East wall
    assert abs(dist - 8.0) < 0.01  # From x=-3 to x=5
    
    print("✓ Wall ray casting test passed")


def test_obstacle_ray_casting():
    """Test ray casting against obstacles."""
    arena = Arena2D()
    
    # Ray from (-2, 0) toward obstacle at (2, 0) size 1x1
    origin = np.array([-2.0, 0.0])
    direction = np.array([1.0, 0.0])
    dist, hit_type, hit_idx = arena.ray_cast(origin, direction, 10.0)
    
    assert hit_type == 'obstacle'
    assert hit_idx == 0  # First obstacle
    # Obstacle at x=2, size 1 -> left edge at x=1.5
    # Ray from x=-2 to x=1.5 = 3.5m
    assert abs(dist - 3.5) < 0.01
    
    print("✓ Obstacle ray casting test passed")


def test_robot_robot_collision():
    """Test robot-robot collision detection and resolution."""
    arena = Arena2D()
    physics = PhysicsEngine2D(arena)
    
    robot1 = Robot2D(0)
    robot2 = Robot2D(1)
    robot1.reset(-0.1, 0, 0)
    robot2.reset(0.1, 0, 0)  # Overlapping (distance 0.2 < 0.3 combined radius)
    
    collision = physics.check_robot_robot_collision(robot1, robot2)
    assert collision is not None
    assert collision.penetration_depth > 0
    
    # Resolve
    physics.resolve_robot_robot_collisions([robot1, robot2])
    
    # Check separation
    dist = np.hypot(robot1.state.x - robot2.state.x, robot1.state.y - robot2.state.y)
    combined_radius = robot1.collision_radius + robot2.collision_radius
    assert dist >= combined_radius - 0.01
    
    print("✓ Robot-robot collision test passed")


def test_physics_step():
    """Test complete physics step with collisions."""
    arena = Arena2D()
    physics = PhysicsEngine2D(arena)
    
    robot = Robot2D(0)
    robot.reset(4.8, 0, 0)
    robot.set_command(1.0, 0.0)
    robot.step_with_command(0.0)  # Initialize wheel velocities
    
    # Step towards wall
    for _ in range(50):
        robot.step(0.02)
        physics.step([robot], 0.02)
    
    # Should be stopped at wall
    assert robot.state.x < 5.0
    assert robot.state.x > 4.8
    assert robot.state.v < 0.1  # Nearly stopped
    
    print("✓ Physics step test passed")


def test_multi_robot_physics():
    """Test physics with multiple robots."""
    arena = Arena2D()
    physics = PhysicsEngine2D(arena)
    
    robots = [Robot2D(i) for i in range(3)]
    robots[0].reset(-1.0, 0, 0)
    robots[1].reset(0.0, 0, 0)
    robots[2].reset(1.0, 0, 0)
    
    robots[0].set_command(1.0, 0.0)
    robots[2].set_command(-1.0, 0.0)
    for r in robots:
        r.step_with_command(0.0)  # Initialize wheel velocities
    
    for _ in range(100):
        for r in robots:
            r.step(0.02)
        physics.step(robots, 0.02)
    
    # Check no interpenetration
    for i in range(3):
        for j in range(i+1, 3):
            dist = np.hypot(robots[i].state.x - robots[j].state.x,
                           robots[i].state.y - robots[j].state.y)
            min_dist = robots[i].collision_radius + robots[j].collision_radius
            assert dist >= min_dist - 0.01
    
    print("✓ Multi-robot physics test passed")


if __name__ == "__main__":
    from pathlib import Path
    test_arena_bounds()
    test_obstacle_collision()
    test_wall_ray_casting()
    test_obstacle_ray_casting()
    test_robot_robot_collision()
    test_physics_step()
    test_multi_robot_physics()
    print("\n=== All collision/physics tests passed! ===")