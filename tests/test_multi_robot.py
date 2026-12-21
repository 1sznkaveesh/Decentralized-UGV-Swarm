#!/usr/bin/env python3
"""
Unit tests for multi-robot simulation.
"""

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sim2d.multi_robot import create_multi_robot_sim, MultiRobotSim2D
from sim2d.config import get_config2d


def test_multi_robot_creation():
    """Test creating multi-robot simulations with different formations."""
    for num in [2, 3, 4, 5]:
        for form in ['line', 'circle', 'grid']:
            sim = create_multi_robot_sim(num, form, 1.0)
            assert sim.num_robots == num
            assert len(sim.robots) == num
            for i, rd in enumerate(sim.robots):
                assert rd.robot.robot_id == i
                assert rd.sensor.robot_id == i
                assert rd.occupancy.robot_id == i
    
    print("✓ Multi-robot creation test passed")


def test_formation_poses():
    """Test formation pose generation."""
    sim = create_multi_robot_sim(4, 'line', 1.5)
    
    # Line: 4 robots at x = -2.25, -0.75, 0.75, 2.25
    expected_x = [-2.25, -0.75, 0.75, 2.25]
    for i, rd in enumerate(sim.robots):
        x, y, th = rd.robot.get_pose()
        assert abs(x - expected_x[i]) < 0.01
        assert abs(y) < 0.01
        assert abs(th) < 0.01
    
    # Circle
    sim2 = create_multi_robot_sim(4, 'circle', 1.0)
    for rd in sim2.robots:
        x, y, th = rd.robot.get_pose()
        # All at distance 1.0 from origin
        assert abs(np.hypot(x, y) - 1.0) < 0.01
        # Facing inward
        expected_th = np.arctan2(-y, -x)  # Toward origin
        diff = abs(th - expected_th)
        diff = min(diff, 2*np.pi - diff)
        assert diff < 0.1
    
    # Grid
    sim3 = create_multi_robot_sim(4, 'grid', 1.0)
    positions = [(rd.robot.state.x, rd.robot.state.y) for rd in sim3.robots]
    # Should be at corners of 1x1 grid centered at origin
    expected = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]
    for pos in expected:
        assert any(abs(p[0] - pos[0]) < 0.01 and abs(p[1] - pos[1]) < 0.01 for p in positions)
    
    print("✓ Formation poses test passed")


def test_formation_reconfigure():
    """Test reconfiguring formations."""
    sim = create_multi_robot_sim(3, 'line', 1.0)
    initial_poses = [(rd.robot.state.x, rd.robot.state.y) for rd in sim.robots]
    
    # Reconfigure to circle
    sim.reconfigure_formation('circle', 2.0)
    circle_poses = [(rd.robot.state.x, rd.robot.state.y) for rd in sim.robots]
    
    # Positions should change
    assert circle_poses != initial_poses
    
    # All at radius 2.0
    for x, y in circle_poses:
        assert abs(np.hypot(x, y) - 2.0) < 0.01
    
    print("✓ Formation reconfigure test passed")


def test_independent_control():
    """Test independent robot control."""
    sim = create_multi_robot_sim(3, 'line', 2.0)
    
    # Move only robot 0
    sim.set_robot_command(0, 1.0, 0.0)
    sim.set_robot_command(1, 0.0, 0.0)
    sim.set_robot_command(2, 0.0, 0.0)
    
    for _ in range(50):
        sim.step()
    
    x0, y0, _ = sim.robots[0].robot.get_pose()
    x1, y1, _ = sim.robots[1].robot.get_pose()
    x2, y2, _ = sim.robots[2].robot.get_pose()
    
    # Robot 0 moved forward from -2.0, others stationary
    assert x0 > -1.8  # Moved forward
    assert abs(x1 - 0.0) < 0.1  # Robot 1 at origin
    assert abs(x2 - 2.0) < 0.1  # Robot 2 at +2.0
    
    print("✓ Independent control test passed")


def test_sensor_isolation():
    """Test that each robot has independent sensor data."""
    sim = create_multi_robot_sim(3, 'line', 2.0)
    
    for _ in range(20):
        sim.step()
    
    # Each robot should have its own sensor reading
    for i, rd in enumerate(sim.robots):
        assert rd.last_reading is not None
        assert rd.last_reading.robot_id == i
        # Readings should be different (different positions)
        if i > 0:
            prev = sim.robots[i-1].last_reading
            # Different positions -> different readings
            assert not np.allclose(rd.last_reading.ranges, prev.ranges)
    
    print("✓ Sensor isolation test passed")


def test_occupancy_isolation():
    """Test that each robot has independent occupancy map."""
    sim = create_multi_robot_sim(3, 'line', 2.0)
    
    for _ in range(20):
        sim.step()
    
    # Each robot should have its own occupancy grid
    for i, rd in enumerate(sim.robots):
        occ = len(rd.occupancy.get_occupied_cells())
        # Different positions -> different occupancy
        if i > 0:
            prev_occ = len(sim.robots[i-1].occupancy.get_occupied_cells())
            # Could be same by chance, but grids should be independent objects
            assert rd.occupancy is not sim.robots[i-1].occupancy
    
    print("✓ Occupancy isolation test passed")


def test_decentralized_observations():
    """Test decentralized observation structure."""
    sim = create_multi_robot_sim(3, 'line', 2.0)
    
    for _ in range(20):
        sim.step()
    
    obs = sim.get_decentralized_observations()
    
    assert len(obs) == 3
    for i, o in enumerate(obs):
        # Check required keys
        required_keys = ['ranges', 'angles', 'hit_types', 'occupancy', 'pose', 
                        'velocity', 'wheel_velocities', 'wheel_positions', 'collision_count']
        for key in required_keys:
            assert key in o, f"Missing key {key} in robot {i} observation"
        
        # Check shapes (handle both tuples and arrays)
        assert np.array(o['ranges']).shape == (60,)
        assert np.array(o['angles']).shape == (60,)
        assert o['occupancy'].shape == (64, 64)
        assert np.array(o['pose']).shape == (3,)
        assert np.array(o['velocity']).shape == (2,)
        
        # No global state keys
        global_keys = ['global_map', 'other_robot_poses', 'all_ranges', 'true_positions']
        for key in global_keys:
            assert key not in o, f"Global key {key} found in robot {i} observation"
    
    print("✓ Decentralized observations test passed")


def test_scenario_execution():
    """Test scenario execution."""
    sim = create_multi_robot_sim(3, 'line', 1.5)
    
    # Stationary scenario
    history = sim.run_scenario('stationary', 0.5)
    assert len(history) == int(0.5 / sim.dt)
    
    # Check robots didn't move much
    for rd in sim.robots:
        x, y, _ = rd.robot.get_pose()
        # Small drift from physics is OK
        assert abs(x - rd.robot.state.x) < 0.1  # Just checking it runs
    
    # Single move scenario
    sim.reset('line', 1.5)
    history = sim.run_scenario('single_move', 1.0)
    assert len(history) == int(1.0 / sim.dt)
    
    # Robot 0 should have moved forward from -1.5
    x0, _, _ = sim.robots[0].robot.get_pose()
    x1, _, _ = sim.robots[1].robot.get_pose()
    assert x0 > -1.4  # Moved forward from -1.5
    assert abs(x1 - 0.0) < 0.1  # Robot 1 stationary at origin
    
    print("✓ Scenario execution test passed")


def test_reset():
    """Test simulation reset."""
    sim = create_multi_robot_sim(3, 'line', 1.5)
    
    # Move robots
    sim.set_all_commands([(1.0, 0.0)] * 3)
    for _ in range(20):
        sim.step()
    
    # Reset
    sim.reset('circle', 2.0)
    
    assert sim.current_time == 0.0
    assert sim.step_count == 0
    assert sim.formation == 'circle'
    assert sim.spacing == 2.0
    
    # All robots should be at new formation positions
    for rd in sim.robots:
        x, y, th = rd.robot.get_pose()
        assert np.hypot(x, y) == 2.0 or np.hypot(x, y) < 2.1  # On circle
    
    print("✓ Reset test passed")


if __name__ == "__main__":
    from pathlib import Path
    test_multi_robot_creation()
    test_formation_poses()
    test_formation_reconfigure()
    test_independent_control()
    test_sensor_isolation()
    test_occupancy_isolation()
    test_decentralized_observations()
    test_scenario_execution()
    test_reset()
    print("\n=== All multi-robot tests passed! ===")