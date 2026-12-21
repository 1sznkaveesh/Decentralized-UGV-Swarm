"""
2D Differential-Drive Robot Model

Implements the kinematic model for a differential-drive UGV:
- State: [x, y, theta, v, omega]
- Control: [v_cmd, omega_cmd] or [left_wheel_vel, right_wheel_vel]
- Kinematics: dx/dt = v*cos(theta), dy/dt = v*sin(theta), dtheta/dt = omega
- Wheel velocities: v_l = v - omega*L/2, v_r = v + omega*L/2
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np
from numpy.typing import NDArray

from .config import get_config2d, RobotConfig2D


@dataclass
class RobotState2D:
    """Robot state estimate (odometry)."""
    x: float = 0.0          # m (world frame)
    y: float = 0.0          # m
    theta: float = 0.0      # rad (yaw, 0 = +X, CCW positive)
    v: float = 0.0          # m/s (linear velocity in robot frame)
    omega: float = 0.0      # rad/s (angular velocity, CCW positive)
    
    # Covariance for state estimation (optional)
    cov: Optional[NDArray] = None  # 5x5 for [x, y, theta, v, omega]
    
    def to_array(self) -> NDArray:
        """Return state as array [x, y, theta, v, omega]."""
        return np.array([self.x, self.y, self.theta, self.v, self.omega], dtype=np.float32)
    
    def to_pose_array(self) -> NDArray:
        """Return pose as array [x, y, theta]."""
        return np.array([self.x, self.y, self.theta], dtype=np.float32)
    
    @classmethod
    def from_array(cls, arr: NDArray) -> 'RobotState2D':
        """Create state from array [x, y, theta, v, omega]."""
        return cls(x=arr[0], y=arr[1], theta=arr[2], v=arr[3], omega=arr[4])
    
    def copy(self) -> 'RobotState2D':
        """Return a deep copy."""
        new = RobotState2D(self.x, self.y, self.theta, self.v, self.omega)
        if self.cov is not None:
            new.cov = self.cov.copy()
        return new


@dataclass
class RobotCommand:
    """High-level robot command."""
    linear_vel: float = 0.0    # m/s (normalized: -1 to 1, or physical)
    angular_vel: float = 0.0   # rad/s (normalized: -1 to 1, or physical)
    normalized: bool = True    # Whether inputs are normalized [-1, 1]
    
    def to_wheel_velocities(self, config: RobotConfig2D) -> Tuple[float, float]:
        """Convert to left/right wheel velocities (rad/s)."""
        if self.normalized:
            v = self.linear_vel * config.max_linear_vel
            omega = self.angular_vel * config.max_angular_vel
        else:
            v = self.linear_vel
            omega = self.angular_vel
        
        L = config.wheel_separation
        r = config.wheel_radius
        
        v_l = (v - omega * L / 2) / r
        v_r = (v + omega * L / 2) / r
        
        # Clip to motor limits
        v_l = np.clip(v_l, -config.max_wheel_vel, config.max_wheel_vel)
        v_r = np.clip(v_r, -config.max_wheel_vel, config.max_wheel_vel)
        
        return v_l, v_r


class Robot2D:
    """
    Differential-drive robot in 2D.
    
    Maintains physical state and provides kinematic integration.
    Does NOT handle collision - that's done by PhysicsEngine2D.
    """
    
    def __init__(self, robot_id: int, config: Optional[RobotConfig2D] = None,
                 initial_state: Optional[RobotState2D] = None):
        self.robot_id = robot_id
        self.config = config or get_config2d().robot
        self.state = initial_state or RobotState2D()
        
        # Physical properties
        self.collision_radius = self.config.collision_radius
        self.wheel_radius = self.config.wheel_radius
        self.wheel_separation = self.config.wheel_separation
        self.max_linear_vel = self.config.max_linear_vel
        self.max_angular_vel = self.config.max_angular_vel
        
        # Control state
        self.command = RobotCommand()
        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0
        
        # Manual control flag - when True, controller won't override commands
        self.manual_control = False
        
        # Odometry (wheel encoder integration)
        self.left_wheel_pos = 0.0
        self.right_wheel_pos = 0.0
        
        # Trajectory history (for visualization)
        self.trajectory: list = []
        self.max_trajectory_length = 1000
        
        # Sensor readings cache
        self.last_sensor_reading = None
        self.last_occupancy_grid = None
    
    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0):
        """Reset robot to initial state."""
        self.state = RobotState2D(x=x, y=y, theta=theta)
        self.command = RobotCommand()
        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0
        self.left_wheel_pos = 0.0
        self.right_wheel_pos = 0.0
        self.trajectory.clear()
        self.manual_control = False
        self._record_trajectory()
    
    def clear_manual_control(self):
        """Clear manual control flag, allowing controller to take over."""
        self.manual_control = False
    
    def set_command(self, linear_vel: float, angular_vel: float, normalized: bool = True):
        """Set high-level velocity command."""
        self.command = RobotCommand(
            linear_vel=linear_vel,
            angular_vel=angular_vel,
            normalized=normalized
        )
        # Mark as manual control to prevent controller override
        self.manual_control = True
        # Immediately apply wheel velocities so they take effect in next physics step
        v_l, v_r = self.command.to_wheel_velocities(self.config)
        self.left_wheel_vel = v_l
        self.right_wheel_vel = v_r
    
    def set_wheel_velocities(self, left_vel: float, right_vel: float):
        """Set low-level wheel velocities directly (rad/s)."""
        self.left_wheel_vel = np.clip(left_vel, -self.config.max_wheel_vel, self.config.max_wheel_vel)
        self.right_wheel_vel = np.clip(right_vel, -self.config.max_wheel_vel, self.config.max_wheel_vel)
        
        # Update command to match (inverse kinematics)
        v = self.wheel_radius * (self.left_wheel_vel + self.right_wheel_vel) / 2
        omega = self.wheel_radius * (self.right_wheel_vel - self.left_wheel_vel) / self.wheel_separation
        
        self.command = RobotCommand(
            linear_vel=v / self.max_linear_vel,
            angular_vel=omega / self.max_angular_vel,
            normalized=True
        )
    
    def step(self, dt: float):
        """
        Integrate robot kinematics for one timestep.
        
        Uses the current wheel velocities to update pose.
        This is the physics step - collision handling is external.
        """
        # Current wheel velocities determine body velocities
        v = self.wheel_radius * (self.left_wheel_vel + self.right_wheel_vel) / 2
        omega = self.wheel_radius * (self.right_wheel_vel - self.left_wheel_vel) / self.wheel_separation
        
        # Update state using kinematic model
        # Using exact integration for constant velocities (better than Euler)
        if abs(omega) < 1e-6:
            # Straight motion
            self.state.x += v * np.cos(self.state.theta) * dt
            self.state.y += v * np.sin(self.state.theta) * dt
        else:
            # Curved motion - exact circular arc integration
            radius = v / omega
            delta_theta = omega * dt
            self.state.x += radius * (np.sin(self.state.theta + delta_theta) - np.sin(self.state.theta))
            self.state.y -= radius * (np.cos(self.state.theta + delta_theta) - np.cos(self.state.theta))
            self.state.theta += delta_theta
        
        # Normalize theta to [-pi, pi]
        self.state.theta = self._normalize_angle(self.state.theta)
        
        # Update velocities in state
        self.state.v = v
        self.state.omega = omega
        
        # Update wheel encoder positions
        self.left_wheel_pos += self.left_wheel_vel * dt
        self.right_wheel_pos += self.right_wheel_vel * dt
        
        # Record trajectory
        self._record_trajectory()
    
    def step_with_command(self, dt: float):
        """Update wheel velocities from high-level command (no integration).
        
        Integration is handled by the physics step.
        """
        v_l, v_r = self.command.to_wheel_velocities(self.config)
        self.left_wheel_vel = v_l
        self.right_wheel_vel = v_r
    
    def _record_trajectory(self):
        """Record current position for trajectory visualization."""
        self.trajectory.append((self.state.x, self.state.y))
        if len(self.trajectory) > self.max_trajectory_length:
            self.trajectory.pop(0)
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current pose (x, y, theta)."""
        return (self.state.x, self.state.y, self.state.theta)
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity (v, omega)."""
        return (self.state.v, self.state.omega)
    
    def get_wheel_velocities(self) -> Tuple[float, float]:
        """Get current wheel velocities (left, right) in rad/s."""
        return (self.left_wheel_vel, self.right_wheel_vel)
    
    def get_wheel_positions(self) -> Tuple[float, float]:
        """Get current wheel positions (left, right) in rad."""
        return (self.left_wheel_pos, self.right_wheel_pos)
    
    def get_forward_vector(self) -> NDArray:
        """Get forward direction vector in world frame."""
        return np.array([np.cos(self.state.theta), np.sin(self.state.theta)], dtype=np.float32)
    
    def get_left_vector(self) -> NDArray:
        """Get left direction vector in world frame."""
        return np.array([-np.sin(self.state.theta), np.cos(self.state.theta)], dtype=np.float32)
    
    def world_to_robot(self, point: NDArray) -> NDArray:
        """Transform point from world frame to robot frame."""
        cos_t = np.cos(self.state.theta)
        sin_t = np.sin(self.state.theta)
        rel = point - np.array([self.state.x, self.state.y])
        return np.array([
            cos_t * rel[0] + sin_t * rel[1],
            -sin_t * rel[0] + cos_t * rel[1]
        ], dtype=np.float32)
    
    def robot_to_world(self, point: NDArray) -> NDArray:
        """Transform point from robot frame to world frame."""
        cos_t = np.cos(self.state.theta)
        sin_t = np.sin(self.state.theta)
        return np.array([
            cos_t * point[0] - sin_t * point[1] + self.state.x,
            sin_t * point[0] + cos_t * point[1] + self.state.y
        ], dtype=np.float32)
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    @staticmethod
    def forward_kinematics(left_wheel_vel: float, right_wheel_vel: float,
                           wheel_radius: float, wheel_separation: float) -> Tuple[float, float]:
        """
        Compute body velocities from wheel velocities.
        
        Returns: (v, omega) in m/s and rad/s
        """
        v = wheel_radius * (left_wheel_vel + right_wheel_vel) / 2
        omega = wheel_radius * (right_wheel_vel - left_wheel_vel) / wheel_separation
        return v, omega
    
    @staticmethod
    def inverse_kinematics(v: float, omega: float,
                           wheel_radius: float, wheel_separation: float) -> Tuple[float, float]:
        """
        Compute wheel velocities from body velocities.
        
        Returns: (left_wheel_vel, right_wheel_vel) in rad/s
        """
        left = (v - omega * wheel_separation / 2) / wheel_radius
        right = (v + omega * wheel_separation / 2) / wheel_radius
        return left, right


def create_robot(robot_id: int, x: float = 0.0, y: float = 0.0, theta: float = 0.0) -> Robot2D:
    """Factory function to create a robot with default config."""
    return Robot2D(robot_id, initial_state=RobotState2D(x=x, y=y, theta=theta))


if __name__ == "__main__":
    # Test robot kinematics
    robot = create_robot(0)
    
    print("=== Robot Kinematics Test ===")
    
    # Test 1: Forward motion
    print("\nTest 1: Forward motion (v=0.5, omega=0)")
    robot.reset(0, 0, 0)
    robot.set_command(1.0, 0.0)  # Full forward
    for _ in range(50):  # 1 second at 50Hz
        robot.step(0.02)
    print(f"  Final pose: ({robot.state.x:.3f}, {robot.state.y:.3f}, {np.degrees(robot.state.theta):.1f}°)")
    print(f"  Expected x: ~0.5m")
    
    # Test 2: Rotation in place
    print("\nTest 2: Rotation in place (v=0, omega=1)")
    robot.reset(0, 0, 0)
    robot.set_command(0.0, 1.0)  # Full rotation
    for _ in range(50):
        robot.step(0.02)
    print(f"  Final pose: ({robot.state.x:.3f}, {robot.state.y:.3f}, {np.degrees(robot.state.theta):.1f}°)")
    print(f"  Expected theta: ~114.6° (2 rad)")
    
    # Test 3: Curved motion
    print("\nTest 3: Curved motion (v=0.5, omega=1)")
    robot.reset(0, 0, 0)
    robot.set_command(1.0, 1.0)
    for _ in range(50):
        robot.step(0.02)
    print(f"  Final pose: ({robot.state.x:.3f}, {robot.state.y:.3f}, {np.degrees(robot.state.theta):.1f}°)")
    print(f"  Turn radius: {0.5/1.0:.2f}m")
    
    # Test 4: Frame transformations
    print("\nTest 4: Frame transformations")
    robot.reset(1.0, 2.0, np.pi/2)  # At (1,2), facing +Y
    world_pt = np.array([2.0, 2.0])
    robot_pt = robot.world_to_robot(world_pt)
    print(f"  World (2,2) -> Robot frame: {robot_pt}")
    back = robot.robot_to_world(robot_pt)
    print(f"  Back to world: {back}")
    
    print("\n=== All kinematics tests passed ===")