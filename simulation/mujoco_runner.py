"""
MuJoCo simulation runner for the decentralized UGV swarm.

Handles simulation stepping, rendering, sensor data extraction, and control application.
"""

import mujoco
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from .scene_builder import build_single_robot_scene
from .config import get_config, RobotConfig, SimulationConfig


@dataclass
class SensorData:
    """Container for robot sensor readings."""
    # IMU
    accelerometer: np.ndarray  # [3] - linear acceleration + gravity (m/s^2)
    gyro: np.ndarray           # [3] - angular velocity (rad/s)
    
    # Wheel encoders
    wheel_left_pos: float      # rad
    wheel_right_pos: float     # rad
    wheel_left_vel: float      # rad/s
    wheel_right_vel: float     # rad/s
    
    # Ground truth (FOR EVALUATION ONLY)
    root_pos: np.ndarray       # [3] - world position (m)
    root_quat: np.ndarray      # [4] - world orientation quaternion [w, x, y, z]
    root_linvel: np.ndarray    # [3] - world linear velocity (m/s)
    root_angvel: np.ndarray    # [3] - world angular velocity (rad/s)
    
    # Contact sensors
    front_touch: bool
    rear_touch: bool
    left_touch: bool
    right_touch: bool
    
    # Cameras
    cam_left: Optional[np.ndarray] = None   # [H, W, 3] RGB
    cam_right: Optional[np.ndarray] = None  # [H, W, 3] RGB


@dataclass
class RobotState:
    """Robot state estimate (from odometry/sensors, not ground truth)."""
    x: float = 0.0          # m
    y: float = 0.0          # m
    theta: float = 0.0      # rad (yaw, 0 = +X)
    v: float = 0.0          # m/s (linear velocity)
    omega: float = 0.0      # rad/s (angular velocity)


class MuJoCoRunner:
    """High-level MuJoCo simulation runner."""
    
    def __init__(self, config_dir: str = "configs", render_width: int = 320, render_height: int = 240):
        self.config = get_config(config_dir)
        self.robot_config: RobotConfig = self.config.robot
        self.sim_config: SimulationConfig = self.config.simulation
        
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.renderer: Optional[mujoco.Renderer] = None
        self.render_width = render_width
        self.render_height = render_height
        
        # Sensor indices for fast access
        self._sensor_indices: Dict[str, Tuple[int, int]] = {}
        self._camera_indices: Dict[str, int] = {}
        
        # Time tracking
        self.sim_time: float = 0.0
        self.step_count: int = 0
    
    def load_scene(self, robot_pos: Tuple[float, float, float] = (0.0, 0.0, 0.05),
                   robot_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)) -> None:
        """Load the simulation scene."""
        self.model, self.data = build_single_robot_scene(
            config_dir="configs",
            robot_pos=robot_pos,
            robot_quat=robot_quat
        )
        
        # Initialize renderer
        self.renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)
        
        # Cache sensor indices
        self._cache_sensor_indices()
        self._cache_camera_indices()
        
        # Reset time
        self.sim_time = 0.0
        self.step_count = 0
    
    def _cache_sensor_indices(self) -> None:
        """Cache sensor address and dimension for fast access."""
        for i in range(self.model.nsensor):
            name = self.model.sensor(i).name
            adr = self.model.sensor_adr[i]
            dim = self.model.sensor_dim[i]
            self._sensor_indices[name] = (adr, dim)
    
    def _cache_camera_indices(self) -> None:
        """Cache camera indices."""
        for i in range(self.model.ncam):
            name = self.model.camera(i).name
            self._camera_indices[name] = i
    
    def step(self, n_steps: int = 1) -> None:
        """Advance simulation by n physics steps."""
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self.sim_time += self.model.opt.timestep
            self.step_count += 1
    
    def step_physics(self, ctrl: np.ndarray, n_substeps: int = 1) -> None:
        """
        Apply control and step physics.
        
        Args:
            ctrl: Control array [left_wheel_vel, right_wheel_vel] (rad/s)
            n_substeps: Number of physics substeps per control step
        """
        self.data.ctrl[:] = ctrl
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)
            self.sim_time += self.model.opt.timestep
            self.step_count += 1
    
    def get_sensor_data(self) -> SensorData:
        """Extract all sensor readings."""
        def get_sensor(name: str) -> np.ndarray:
            adr, dim = self._sensor_indices[name]
            return self.data.sensordata[adr:adr+dim].copy()
        
        def get_scalar_sensor(name: str) -> float:
            adr, dim = self._sensor_indices[name]
            return float(self.data.sensordata[adr])
        
        return SensorData(
            accelerometer=get_sensor('accelerometer'),
            gyro=get_sensor('gyro'),
            wheel_left_pos=get_scalar_sensor('wheel_left_pos'),
            wheel_right_pos=get_scalar_sensor('wheel_right_pos'),
            wheel_left_vel=get_scalar_sensor('wheel_left_vel'),
            wheel_right_vel=get_scalar_sensor('wheel_right_vel'),
            root_pos=get_sensor('root_pos'),
            root_quat=get_sensor('root_quat'),
            root_linvel=get_sensor('root_linvel'),
            root_angvel=get_sensor('root_angvel'),
            front_touch=bool(get_scalar_sensor('front_touch')),
            rear_touch=bool(get_scalar_sensor('rear_touch')),
            left_touch=bool(get_scalar_sensor('left_touch')),
            right_touch=bool(get_scalar_sensor('right_touch')),
        )
    
    def render_camera(self, camera_name: str) -> np.ndarray:
        """Render a camera view."""
        if self.renderer is None:
            raise RuntimeError("Renderer not initialized. Call load_scene() first.")
        
        cam_id = self._camera_indices[camera_name]
        self.renderer.update_scene(self.data, camera=cam_id)
        return self.renderer.render()
    
    def render_stereo(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render both stereo cameras."""
        left = self.render_camera('cam_left')
        right = self.render_camera('cam_right')
        return left, right
    
    def set_wheel_velocities(self, left_vel: float, right_vel: float) -> None:
        """Set wheel velocity commands (rad/s)."""
        self.data.ctrl[0] = np.clip(left_vel, -10.0, 10.0)
        self.data.ctrl[1] = np.clip(right_vel, -10.0, 10.0)
    
    def set_body_velocity(self, linear_vel: float, angular_vel: float) -> None:
        """
        Set robot body velocity command (m/s, rad/s).
        Converts to wheel velocities using differential drive kinematics.
        """
        r = self.robot_config.wheel_radius
        L = self.robot_config.wheel_separation
        
        # v = (v_r + v_l) / 2
        # omega = (v_r - v_l) / L
        # => v_l = v - omega * L / 2
        # => v_r = v + omega * L / 2
        v_l = linear_vel - angular_vel * L / 2
        v_r = linear_vel + angular_vel * L / 2
        
        # Convert to wheel angular velocities (rad/s)
        omega_l = v_l / r
        omega_r = v_r / r
        
        # Clip to actuator limits
        max_vel = self.robot_config.max_wheel_vel
        omega_l = np.clip(omega_l, -max_vel, max_vel)
        omega_r = np.clip(omega_r, -max_vel, max_vel)
        
        self.set_wheel_velocities(omega_l, omega_r)
    
    def get_robot_ground_truth(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get ground truth state (FOR EVALUATION ONLY)."""
        pos = self.data.sensordata[self._sensor_indices['root_pos'][0]:self._sensor_indices['root_pos'][0]+3]
        quat = self.data.sensordata[self._sensor_indices['root_quat'][0]:self._sensor_indices['root_quat'][0]+4]
        linvel = self.data.sensordata[self._sensor_indices['root_linvel'][0]:self._sensor_indices['root_linvel'][0]+3]
        angvel = self.data.sensordata[self._sensor_indices['root_angvel'][0]:self._sensor_indices['root_angvel'][0]+3]
        return pos.copy(), quat.copy(), linvel.copy(), angvel.copy()
    
    def reset(self, robot_pos: Tuple[float, float, float] = (0.0, 0.0, 0.05),
              robot_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)) -> None:
        """Reset simulation to initial state."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = robot_pos
        self.data.qpos[3:7] = robot_quat
        mujoco.mj_forward(self.model, self.data)
        self.sim_time = 0.0
        self.step_count = 0
    
    def close(self) -> None:
        """Clean up resources."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.model = None
        self.data = None


class Simulator:
    """High-level simulator orchestrating physics, perception, and control loops."""
    
    def __init__(self, config_dir: str = "configs", render_width: int = 320, render_height: int = 240):
        self.runner = MuJoCoRunner(config_dir, render_width, render_height)
        self.robot_config = self.runner.robot_config
        self.sim_config = self.runner.sim_config
        
        # Control loop timing
        self.physics_dt = self.sim_config.timestep
        self.control_dt = self.sim_config.control_timestep
        self.camera_dt = self.sim_config.camera_timestep
        
        self.n_physics_per_control = int(self.control_dt / self.physics_dt)
        self.n_physics_per_camera = int(self.camera_dt / self.physics_dt)
        
        # State
        self.last_control_time = 0.0
        self.last_camera_time = 0.0
        self.latest_camera_images: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)
        
        # Load scene
        self.runner.load_scene()
    
    def reset(self, robot_pos: Tuple[float, float, float] = (0.0, 0.0, 0.05),
              robot_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)) -> SensorData:
        """Reset simulator and return initial sensor readings."""
        self.runner.reset(robot_pos, robot_quat)
        self.last_control_time = 0.0
        self.last_camera_time = 0.0
        self.latest_camera_images = (None, None)
        return self.runner.get_sensor_data()
    
    def step_control(self, linear_vel: float, angular_vel: float) -> SensorData:
        """
        Execute one control step (20 Hz).
        
        Args:
            linear_vel: Desired linear velocity (m/s), clipped to max_linear_vel
            angular_vel: Desired angular velocity (rad/s), clipped to max_angular_vel
            
        Returns:
            SensorData after the control step
        """
        # Clip commands
        linear_vel = np.clip(linear_vel, -self.robot_config.max_linear_vel, self.robot_config.max_linear_vel)
        angular_vel = np.clip(angular_vel, -self.robot_config.max_angular_vel, self.robot_config.max_angular_vel)
        
        # Apply control and step physics
        self.runner.set_body_velocity(linear_vel, angular_vel)
        self.runner.step_physics(self.runner.data.ctrl.copy(), self.n_physics_per_control)
        
        # Update camera if needed
        self.last_control_time += self.control_dt
        if self.last_control_time - self.last_camera_time >= self.camera_dt - 1e-6:
            self.latest_camera_images = self.runner.render_stereo()
            self.last_camera_time = self.last_control_time
        
        # Get sensor data
        sensor_data = self.runner.get_sensor_data()
        sensor_data.cam_left = self.latest_camera_images[0]
        sensor_data.cam_right = self.latest_camera_images[1]
        
        return sensor_data
    
    def step_physics_only(self, n_steps: int = 1) -> SensorData:
        """Step physics only without control (for initialization)."""
        self.runner.step(n_steps)
        return self.runner.get_sensor_data()
    
    def get_ground_truth(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Get ground truth state (FOR EVALUATION ONLY)."""
        return self.runner.get_robot_ground_truth()
    
    def render_cameras(self) -> Tuple[np.ndarray, np.ndarray]:
        """Force render both cameras."""
        return self.runner.render_stereo()
    
    def close(self) -> None:
        """Clean up."""
        self.runner.close()


if __name__ == "__main__":
    # Test runner
    print("Testing MuJoCo runner...")
    
    runner = MuJoCoRunner()
    runner.load_scene()
    
    # Test sensor reading
    sensors = runner.get_sensor_data()
    print(f"Initial accelerometer: {sensors.accelerometer}")
    print(f"Initial gyro: {sensors.gyro}")
    print(f"Wheel positions: L={sensors.wheel_left_pos:.4f}, R={sensors.wheel_right_pos:.4f}")
    
    # Test camera rendering
    left, right = runner.render_stereo()
    print(f"Left camera shape: {left.shape}, mean={np.mean(left):.1f}")
    print(f"Right camera shape: {right.shape}, mean={np.mean(right):.1f}")
    diff = np.mean(np.abs(left.astype(float) - right.astype(float)))
    print(f"Stereo difference: {diff:.2f}")
    
    # Test control
    runner.set_body_velocity(0.2, 0.0)  # 0.2 m/s forward
    for i in range(200):  # 1 second at 200Hz
        runner.step_physics(runner.data.ctrl.copy(), 1)
    
    sensors = runner.get_sensor_data()
    pos, quat, _, _ = runner.get_robot_ground_truth()
    print(f"After 1s forward: pos={pos}, wheel_vel={sensors.wheel_left_vel:.2f}, {sensors.wheel_right_vel:.2f}")
    
    runner.close()
    print("\nRunner test passed!")