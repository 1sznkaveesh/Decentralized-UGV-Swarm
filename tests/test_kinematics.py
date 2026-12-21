#!/usr/bin/env python3
"""
Unit tests for 2D differential-drive kinematics.
"""

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sim2d.robot import Robot2D, RobotState2D, RobotCommand
from sim2d.config import get_config2d


def test_forward_kinematics():
    """Test forward kinematics: wheel velocities -> body velocities."""
    config = get_config2d().robot
    robot = Robot2D(0, config)
    
    # Straight motion: both wheels same speed
    v_l, v_r = 10.0, 10.0
    v, omega = robot.forward_kinematics(v_l, v_r, config.wheel_radius, config.wheel_separation)
    assert abs(v - 0.5) < 0.01, f"Expected v=0.5, got {v}"
    assert abs(omega) < 0.001, f"Expected omega=0, got {omega}"
    
    # Rotation in place: wheels opposite
    v_l, v_r = -10.0, 10.0
    v, omega = robot.forward_kinematics(v_l, v_r, config.wheel_radius, config.wheel_separation)
    assert abs(v) < 0.001, f"Expected v=0, got {v}"
    expected_omega = 2 * config.wheel_radius * 10.0 / config.wheel_separation
    assert abs(omega - expected_omega) < 0.01, f"Expected omega={expected_omega}, got {omega}"
    
    # Curved motion
    v_l, v_r = 5.0, 10.0
    v, omega = robot.forward_kinematics(v_l, v_r, config.wheel_radius, config.wheel_separation)
    expected_v = config.wheel_radius * (5.0 + 10.0) / 2
    expected_omega = config.wheel_radius * (10.0 - 5.0) / config.wheel_separation
    assert abs(v - expected_v) < 0.01
    assert abs(omega - expected_omega) < 0.01
    
    print("✓ Forward kinematics test passed")


def test_inverse_kinematics():
    """Test inverse kinematics: body velocities -> wheel velocities."""
    config = get_config2d().robot
    robot = Robot2D(0, config)
    
    # Straight
    v_l, v_r = robot.inverse_kinematics(0.5, 0.0, config.wheel_radius, config.wheel_separation)
    assert abs(v_l - 10.0) < 0.01
    assert abs(v_r - 10.0) < 0.01
    
    # Rotation
    v_l, v_r = robot.inverse_kinematics(0.0, 2.0, config.wheel_radius, config.wheel_separation)
    expected = config.wheel_separation * 2.0 / (2 * config.wheel_radius)
    assert abs(v_l + expected) < 0.01
    assert abs(v_r - expected) < 0.01
    
    # Curved
    v_l, v_r = robot.inverse_kinematics(0.25, 1.0, config.wheel_radius, config.wheel_separation)
    # v = (v_r + v_l) / 2 * r = 0.25
    # omega = (v_r - v_l) / L * r = 1.0
    expected_v_l = (0.25 - 1.0 * config.wheel_separation / 2) / config.wheel_radius
    expected_v_r = (0.25 + 1.0 * config.wheel_separation / 2) / config.wheel_radius
    assert abs(v_l - expected_v_l) < 0.01
    assert abs(v_r - expected_v_r) < 0.01
    
    print("✓ Inverse kinematics test passed")


def test_kinematic_consistency():
    """Test that forward and inverse kinematics are consistent."""
    config = get_config2d().robot
    robot = Robot2D(0, config)
    
    # Test various velocities
    test_cases = [
        (0.5, 0.0),
        (0.0, 2.0),
        (0.25, 1.0),
        (-0.3, 0.5),
        (0.4, -1.5),
    ]
    
    for v, omega in test_cases:
        v_l, v_r = robot.inverse_kinematics(v, omega, config.wheel_radius, config.wheel_separation)
        v_back, omega_back = robot.forward_kinematics(v_l, v_r, config.wheel_radius, config.wheel_separation)
        assert abs(v - v_back) < 0.001, f"v mismatch: {v} vs {v_back}"
        assert abs(omega - omega_back) < 0.001, f"omega mismatch: {omega} vs {omega_back}"
    
    print("✓ Kinematic consistency test passed")


def test_integration_accuracy():
    """Test numerical integration accuracy."""
    config = get_config2d().robot
    robot = Robot2D(0, config)
    
    # Straight line for 1 second at 0.5 m/s
    robot.reset(0, 0, 0)
    robot.set_command(1.0, 0.0)  # Full forward
    robot.step_with_command(0.0)  # Initialize wheel velocities
    dt = 0.02
    steps = int(1.0 / dt)
    for _ in range(steps):
        robot.step(dt)
    
    expected_x = 0.5 * 1.0  # 0.5 m/s * 1s
    assert abs(robot.state.x - expected_x) < 0.02, f"Position error: {robot.state.x} vs {expected_x}"
    assert abs(robot.state.y) < 0.01, f"Y drift: {robot.state.y}"
    
    # Rotation for 1 second at 2 rad/s
    robot.reset(0, 0, 0)
    robot.set_command(0.0, 1.0)  # Full rotation
    robot.step_with_command(0.0)
    for _ in range(steps):
        robot.step(dt)
    
    expected_theta = 2.0 * 1.0  # 2 rad/s * 1s
    assert abs(robot.state.theta - expected_theta) < 0.05, f"Theta error: {robot.state.theta} vs {expected_theta}"
    assert np.hypot(robot.state.x, robot.state.y) < 0.02, f"Position drift during rotation: {np.hypot(robot.state.x, robot.state.y)}"
    
    print("✓ Integration accuracy test passed")


def test_command_clipping():
    """Test that commands are clipped to limits."""
    config = get_config2d().robot
    robot = Robot2D(0, config)
    
    # Command exceeding limits
    robot.set_command(2.0, 3.0)  # 2x linear, 1.5x angular limit
    v_l, v_r = robot.command.to_wheel_velocities(config)
    
    assert abs(v_l) <= config.max_wheel_vel + 1e-6
    assert abs(v_r) <= config.max_wheel_vel + 1e-6
    
    print("✓ Command clipping test passed")


def test_frame_transforms():
    """Test world<->robot frame transformations."""
    config = get_config2d().robot
    robot = Robot2D(0, config)
    
    # Robot at (1, 2), facing 90 degrees (pi/2, north)
    robot.reset(1.0, 2.0, np.pi/2)
    
    # Point at (2, 2) in world = 1m to the east (right) of robot
    # In robot frame (X forward/north, Y left/west): 
    #   Forward (north) = 0, Left (west) = -1 (east is right = negative left)
    world_pt = np.array([2.0, 2.0])
    robot_pt = robot.world_to_robot(world_pt)
    assert abs(robot_pt[0]) < 0.001, f"Forward component: {robot_pt[0]}"
    assert abs(robot_pt[1] - (-1.0)) < 0.001, f"Left component: {robot_pt[1]}"
    
    # Transform back
    back = robot.robot_to_world(robot_pt)
    assert abs(back[0] - world_pt[0]) < 0.001
    assert abs(back[1] - world_pt[1]) < 0.001
    
    # Point at (1, 3) = 1m forward (north) of robot
    world_pt2 = np.array([1.0, 3.0])
    robot_pt2 = robot.world_to_robot(world_pt2)
    assert abs(robot_pt2[0] - 1.0) < 0.001, f"Forward: {robot_pt2[0]}"
    assert abs(robot_pt2[1]) < 0.001, f"Left: {robot_pt2[1]}"
    
    print("✓ Frame transformation test passed")


if __name__ == "__main__":
    from pathlib import Path
    test_forward_kinematics()
    test_inverse_kinematics()
    test_kinematic_consistency()
    test_integration_accuracy()
    test_command_clipping()
    test_frame_transforms()
    print("\n=== All kinematics tests passed! ===")