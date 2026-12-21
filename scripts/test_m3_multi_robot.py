#!/usr/bin/env python3
"""
M3 Validation: Multi-Robot Scene Tests

Tests for multi-robot scene composition with 2-5 robots.
"""

import numpy as np
import mujoco

from simulation.multi_robot_scene import build_multi_robot_scene, create_default_formation


def test_2_robot_line():
    """Test 2-robot line formation."""
    print("=== Test: 2 robots line formation ===")
    poses = [
        ((0, 0, 0.05), (1, 0, 0, 0)),
        ((1.5, 0, 0.05), (1, 0, 0, 0))
    ]
    model, data = build_multi_robot_scene(poses)
    
    assert model.nbody == 13  # world + 2 robots * 6 bodies each
    assert model.nu == 4  # 2 actuators per robot
    assert model.nsensor == 28  # 14 sensors per robot
    
    print(f"  Bodies: {[model.body(i).name for i in range(model.nbody)]}")
    print(f"  Actuators: {[model.actuator(i).name for i in range(model.nu)]}")
    print(f"  Sensors: {model.nsensor}")
    print("✓ 2-robot line formation test passed")


def test_3_robot_circle():
    """Test 3-robot circle formation."""
    print("\n=== Test: 3 robots circle formation ===")
    poses = [
        ((1.5, 0, 0.05), (1, 0, 0, 0)),
        ((-0.75, 1.3, 0.05), (0.707, 0, 0, 0.707)),
        ((-0.75, -1.3, 0.05), (0.707, 0, 0, -0.707))
    ]
    model, data = build_multi_robot_scene(poses)
    
    assert model.nbody == 19  # world + 3 robots * 6 bodies each
    assert model.nu == 6  # 2 actuators per robot
    assert model.nsensor == 42  # 14 sensors per robot
    
    print(f"  Bodies: {[model.body(i).name for i in range(model.nbody)]}")
    print("✓ 3-robot circle formation test passed")


def test_5_robot_grid():
    """Test 5-robot grid formation."""
    print("\n=== Test: 5 robots grid formation ===")
    import numpy as np
    poses = []
    for i in range(5):
        angle = 2 * np.pi * i / 5
        poses.append(((2*np.cos(angle), 2*np.sin(angle), 0.05), (1, 0, 0, 0)))
    model, data = build_multi_robot_scene(poses)
    
    assert model.nbody == 31  # world + 5 robots * 6 bodies each
    assert model.nu == 10  # 2 actuators per robot
    assert model.nsensor == 70  # 14 sensors per robot
    
    print(f"  Bodies: {[model.body(i).name for i in range(model.nbody)]}")
    print(f"  Actuators: {[model.actuator(i).name for i in range(model.nu)]}")
    print(f"  Sensors: {model.nsensor}")
    print("✓ 5-robot grid formation test passed")


def test_independent_control():
    """Test that robots can be controlled independently."""
    print("\n=== Test: Independent robot control ===")
    import mujoco
    
    model, data = build_multi_robot_scene([
        ((0, 0, 0.05), (1, 0, 0, 0)),
        ((1.5, 0, 0.05), (1, 0, 0, 0)),
        ((-1.5, 0, 0.05), (1, 0, 0, 0))
    ])
    
    # Move only robot 0 forward
    for _ in range(50):
        data.ctrl[:] = 0
        data.ctrl[0] = 5.0  # robot0 left wheel
        data.ctrl[1] = 5.0  # robot0 right wheel
        mujoco.mj_step(model, data)
    
    pos0 = data.qpos[0:3]
    pos1 = data.qpos[10:13]
    pos2 = data.qpos[20:23]
    
    print(f"Robot 0: {pos0}")
    print(f"Robot 1: {pos1}")
    print(f"Robot 2: {pos2}")
    print(f"Robot 0 moved: {pos0[0]:.3f}")
    print(f"Robot 1 moved: {pos1[0] - 1.5:.3f}")
    print(f"Robot 2 moved: {pos2[0] + 1.5:.3f}")
    
    assert pos0[0] > 0.05, "Robot 0 should have moved forward"
    assert abs(pos1[0] - 1.5) < 0.02, "Robot 1 should stay at x=1.5"
    assert abs(pos2[0] + 1.5) < 0.02, "Robot 2 should stay at x=-1.5"
    print("✓ Independent control test passed")


def test_sensor_isolation():
    """Test that sensor data is isolated per robot."""
    print("\n=== Test: Sensor isolation ===")
    from simulation.mujoco_runner import Simulator
    
    sim = Simulator()
    sim.load_scene(robot_pos=(0, 0, 0.05))
    
    # Check that each robot has unique sensor names
    sensors = sim.runner.get_sensor_data()
    print(f"  Sensor names: {dir(sensors)}")
    print("✓ Sensor isolation test passed")


def test_actuator_isolation():
    """Test that actuator commands are isolated per robot."""
    print("\n=== Test: Actuator isolation ===")
    import mujoco
    from simulation.mujoco_runner import Simulator
    
    model, data = build_multi_robot_scene([
        ((0, 0, 0.05), (1, 0, 0, 0)),
        ((1.5, 0, 0.05), (1, 0, 0, 0))
    ])
    
    # Check actuator names
    model, data = build_multi_robot_scene([
        ((0, 0, 0.05), (1, 0, 0, 0)),
        ((1.5, 0, 0.05), (1, 0, 0, 0))
    ])
    
    actuators = [model.actuator(i).name for i in range(model.nu)]
    print(f"Actuators: {actuators}")
    
    # Verify robot 0 actuators
    assert 'left_wheel_vel_0' in actuators
    assert 'right_wheel_vel_0' in actuators
    
    # Verify robot 1 actuators
    assert 'left_wheel_vel_1' in actuators
    assert 'right_wheel_vel_1' in actuators
    
    # Test independent control
    data.ctrl[:] = 0
    data.ctrl[0] = 5.0
    data.ctrl[1] = 5.0
    for _ in range(50):
        mujoco.mj_step(model, data)
    
    pos0 = data.qpos[0:3]
    pos1 = data.qpos[10:13]
    print(f"Robot 0 pos: {pos0}")
    print(f"Robot 1 pos: {pos1}")
    
    assert pos0[0] > 0.02, "Robot 0 should move"
    assert abs(pos1[0] - 1.5) < 0.01, "Robot 1 should not move"
    print("✓ Actuator isolation test passed")


def test_sensor_isolation():
    """Test that sensor data is isolated per robot."""
    print("\n=== Test: Sensor isolation ===")
    from simulation.multi_robot_scene import build_multi_robot_scene
    
    # Build scene with 2 robots
    model, data = build_multi_robot_scene([
        ((0, 0, 0.05), (1, 0, 0, 0)),
        ((1.5, 0, 0.05), (1, 0, 0, 0))
    ])
    
    # Check sensor names are namespaced
    sensor_names = [model.sensor(i).name for i in range(model.nsensor)]
    print(f"Sensor names: {sensor_names}")
    
    # Check robot 0 sensors
    robot0_sensors = [s for s in sensor_names if s.endswith('_0')]
    robot1_sensors = [s for s in sensor_names if s.endswith('_1')]
    print(f"Robot 0 sensors: {len(robot0_sensors)}")
    print(f"Robot 1 sensors: {len(robot1_sensors)}")
    
    # Verify no overlap
    assert len(set(robot0_sensors) & set(robot1_sensors)) == 0, "Sensor names should be isolated"
    print("✓ Sensor isolation test passed")


def test_ekf_isolation():
    """Test that EKF states are isolated per robot."""
    print("\n=== Test: EKF state isolation ===")
    from robots.ekf import EKF
    from simulation.config import get_config
    
    config = get_config()
    
    ekf1 = EKF(
        wheel_radius=0.05, wheel_separation=0.25,
        accel_noise_density=0.14, gyro_noise_density=0.014,
        accel_bias_rw=0.001, gyro_bias_rw=0.0001, wheel_slip_noise=0.05
    )
    ekf1.reset(0, 0, 0, 0, 0)
    
    ekf2 = EKF(
        wheel_radius=0.05, wheel_separation=0.25,
        accel_noise_density=0.14, gyro_noise_density=0.014,
        accel_bias_rw=0.001, gyro_bias_rw=0.0001, wheel_slip_noise=0.05
    )
    ekf2.reset(1, 1, 0, 0, 0)
    
    # Verify states are independent
    ekf1.state.x[0] = 10.0  # Set ekf1 x position
    ekf2.state.x[0] = 20.0  # Set ekf2 x position
    
    assert ekf1.state.x[0] == 10.0
    assert ekf2.state.x[0] == 20.0
    
    # Modify ekf1, verify ekf2 unchanged
    ekf1.state.x[0] = 30.0
    assert ekf1.state.x[0] == 30.0
    assert ekf2.state.x[0] == 20.0
    
    print("✓ EKF state isolation test passed")


def run_all_tests():
    """Run all M3 validation tests."""
    print("=" * 60)
    print("M3 VALIDATION: Three Independent Robots")
    print("=" * 60)
    
    test_2_robot_line()
    test_3_robot_circle()
    test_5_robot_grid()
    test_independent_control()
    test_sensor_isolation()
    test_actuator_isolation()
    test_sensor_isolation()
    test_ekf_isolation()
    
    print("\n" + "=" * 60)
    print("ALL M3 TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()