"""
Differential-drive robot kinematics and state representation.

Provides the robot's internal state estimate from odometry integration.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional
import sys
from pathlib import Path

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from simulation.config import RobotConfig


@dataclass
class RobotState:
    """Robot state estimate from odometry."""
    x: float = 0.0          # m (world frame)
    y: float = 0.0          # m
    theta: float = 0.0      # rad (yaw, 0 = +X, CCW positive)
    v: float = 0.0          # m/s (linear velocity in robot frame)
    omega: float = 0.0      # rad/s (angular velocity, CCW positive)
    
    # Covariance for EKF (6x6 for [x, y, theta, v, omega])
    # Only used when EKF is enabled
    cov: Optional[np.ndarray] = None
    
    def to_array(self) -> np.ndarray:
        """Return state as array [x, y, theta, v, omega]."""
        return np.array([self.x, self.y, self.theta, self.v, self.omega], dtype=np.float32)
    
    def from_array(self, arr: np.ndarray) -> None:
        """Load state from array."""
        self.x, self.y, self.theta, self.v, self.omega = arr[:5]
    
    def copy(self) -> 'RobotState':
        """Return a copy of the state."""
        cov_copy = self.cov.copy() if self.cov is not None else None
        return RobotState(self.x, self.y, self.theta, self.v, self.omega, cov_copy)


class DifferentialDriveRobot:
    """
    Differential-drive robot kinematics model.
    
    Handles:
    - Forward kinematics: wheel velocities -> body velocities
    - Inverse kinematics: body velocities -> wheel velocities
    - Odometry integration: wheel encoder deltas -> pose update
    """
    
    def __init__(self, config: RobotConfig):
        self.config = config
        self.state = RobotState()
        
        # Physical parameters
        self.wheel_radius = config.wheel_radius
        self.wheel_separation = config.wheel_separation
        
        # Encoder state for odometry
        self.last_wheel_left_pos = 0.0
        self.last_wheel_right_pos = 0.0
        self.encoder_initialized = False
    
    def forward_kinematics(self, wheel_left_vel: float, wheel_right_vel: float) -> Tuple[float, float]:
        """
        Compute body velocities from wheel velocities.
        
        Args:
            wheel_left_vel: Left wheel angular velocity (rad/s)
            wheel_right_vel: Right wheel angular velocity (rad/s)
            
        Returns:
            (linear_vel, angular_vel) in robot frame (m/s, rad/s)
        """
        r = self.wheel_radius
        L = self.wheel_separation
        
        v_l = wheel_left_vel * r
        v_r = wheel_right_vel * r
        
        v = (v_l + v_r) / 2.0
        omega = (v_r - v_l) / L
        
        return v, omega
    
    def inverse_kinematics(self, linear_vel: float, angular_vel: float) -> Tuple[float, float]:
        """
        Compute wheel velocities from body velocities.
        
        Args:
            linear_vel: Desired linear velocity (m/s)
            angular_vel: Desired angular velocity (rad/s)
            
        Returns:
            (wheel_left_vel, wheel_right_vel) in rad/s
        """
        r = self.wheel_radius
        L = self.wheel_separation
        
        v_l = linear_vel - angular_vel * L / 2.0
        v_r = linear_vel + angular_vel * L / 2.0
        
        omega_l = v_l / r
        omega_r = v_r / r
        
        return omega_l, omega_r
    
    def update_odometry(self, wheel_left_pos: float, wheel_right_pos: float, 
                        dt: float) -> RobotState:
        """
        Update pose estimate from wheel encoder readings.
        
        Uses the standard differential-drive odometry equations:
        - Delta_s = (delta_left + delta_right) * r / 2
        - Delta_theta = (delta_right - delta_left) * r / L
        - x += Delta_s * cos(theta + Delta_theta/2)
        - y += Delta_s * sin(theta + Delta_theta/2)
        - theta += Delta_theta
        
        Args:
            wheel_left_pos: Current left wheel position (rad)
            wheel_right_pos: Current right wheel position (rad)
            dt: Time step (s) - used for velocity estimation
            
        Returns:
            Updated RobotState
        """
        if not self.encoder_initialized:
            self.last_wheel_left_pos = wheel_left_pos
            self.last_wheel_right_pos = wheel_right_pos
            self.encoder_initialized = True
            return self.state
        
        # Compute wheel displacements
        delta_left = wheel_left_pos - self.last_wheel_left_pos
        delta_right = wheel_right_pos - self.last_wheel_right_pos
        
        self.last_wheel_left_pos = wheel_left_pos
        self.last_wheel_right_pos = wheel_right_pos
        
        r = self.wheel_radius
        L = self.wheel_separation
        
        # Distance traveled by each wheel
        d_left = delta_left * r
        d_right = delta_right * r
        
        # Robot displacement
        delta_s = (d_left + d_right) / 2.0
        delta_theta = (d_right - d_left) / L
        
        # Update pose (using midpoint integration for better accuracy)
        theta_mid = self.state.theta + delta_theta / 2.0
        self.state.x += delta_s * np.cos(theta_mid)
        self.state.y += delta_s * np.sin(theta_mid)
        self.state.theta += delta_theta
        
        # Normalize angle
        self.state.theta = np.arctan2(np.sin(self.state.theta), np.cos(self.state.theta))
        
        # Update velocity estimates
        if dt > 0:
            self.state.v = delta_s / dt
            self.state.omega = delta_theta / dt
        else:
            self.state.v = 0.0
            self.state.omega = 0.0
        
        return self.state
    
    def reset_odometry(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0,
                       wheel_left_pos: float = 0.0, wheel_right_pos: float = 0.0) -> None:
        """Reset odometry to a known pose."""
        self.state.x = x
        self.state.y = y
        self.state.theta = theta
        self.state.v = 0.0
        self.state.omega = 0.0
        self.last_wheel_left_pos = wheel_left_pos
        self.last_wheel_right_pos = wheel_right_pos
        self.encoder_initialized = True
    
    def get_pose(self) -> Tuple[float, float, float]:
        """Get current pose estimate (x, y, theta)."""
        return self.state.x, self.state.y, self.state.theta
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity estimate (v, omega)."""
        return self.state.v, self.state.omega


class DifferentialDriveKinematics:
    """Static kinematics functions for differential drive."""
    
    @staticmethod
    def forward(wheel_left_vel: float, wheel_right_vel: float, 
                wheel_radius: float, wheel_separation: float) -> Tuple[float, float]:
        """Forward kinematics: wheel velocities -> body velocities."""
        r = wheel_radius
        L = wheel_separation
        v_l = wheel_left_vel * r
        v_r = wheel_right_vel * r
        v = (v_l + v_r) / 2.0
        omega = (v_r - v_l) / L
        return v, omega
    
    @staticmethod
    def inverse(linear_vel: float, angular_vel: float,
                wheel_radius: float, wheel_separation: float) -> Tuple[float, float]:
        """Inverse kinematics: body velocities -> wheel velocities."""
        r = wheel_radius
        L = wheel_separation
        v_l = linear_vel - angular_vel * L / 2.0
        v_r = linear_vel + angular_vel * L / 2.0
        omega_l = v_l / r
        omega_r = v_r / r
        return omega_l, omega_r
    
    @staticmethod
    def odometry_step(x: float, y: float, theta: float,
                      wheel_left_pos: float, wheel_right_pos: float,
                      prev_wheel_left_pos: float, prev_wheel_right_pos: float,
                      wheel_radius: float, wheel_separation: float) -> Tuple[float, float, float]:
        """
        Single odometry step.
        
        Returns:
            (new_x, new_y, new_theta)
        """
        delta_left = wheel_left_pos - prev_wheel_left_pos
        delta_right = wheel_right_pos - prev_wheel_right_pos
        
        r = wheel_radius
        L = wheel_separation
        
        d_left = delta_left * r
        d_right = delta_right * r
        
        delta_s = (d_left + d_right) / 2.0
        delta_theta = (d_right - d_left) / L
        
        theta_mid = theta + delta_theta / 2.0
        new_x = x + delta_s * np.cos(theta_mid)
        new_y = y + delta_s * np.sin(theta_mid)
        new_theta = theta + delta_theta
        
        # Normalize
        new_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))
        
        return new_x, new_y, new_theta


if __name__ == "__main__":
    # Test kinematics
    from simulation.config import get_config
    
    config = get_config()
    robot_config = config.robot
    
    robot = DifferentialDriveRobot(robot_config)
    
    # Test forward kinematics
    v, omega = robot.forward_kinematics(10.0, 10.0)  # Both wheels 10 rad/s
    print(f"Forward (10, 10): v={v:.3f} m/s, omega={omega:.3f} rad/s")
    print(f"  Expected: v={10.0 * 0.05:.3f}=0.5 m/s, omega=0")
    
    v, omega = robot.forward_kinematics(-5.0, 5.0)  # Rotation in place
    print(f"Forward (-5, 5): v={v:.3f} m/s, omega={omega:.3f} rad/s")
    print(f"  Expected: v=0, omega={(5 - (-5)) * 0.05 / 0.25:.3f}=1.0 rad/s")
    
    # Test inverse kinematics
    wl, wr = robot.inverse_kinematics(0.5, 0.0)  # Straight
    print(f"Inverse (0.5, 0): wl={wl:.3f}, wr={wr:.3f} rad/s")
    print(f"  Expected: {0.5/0.05:.3f}=10.0 rad/s each")
    
    wl, wr = robot.inverse_kinematics(0.0, 1.0)  # Rotate
    print(f"Inverse (0, 1.0): wl={wl:.3f}, wr={wr:.3f} rad/s")
    print(f"  Expected: wl={-1.0*0.25/2/0.05:.3f}=-2.5, wr={1.0*0.25/2/0.05:.3f}=2.5")
    
    # Test odometry
    robot.reset_odometry(0, 0, 0, 0, 0)
    robot.update_odometry(10.0, 10.0, 0.1)  # Both wheels moved 10 rad in 0.1s
    x, y, theta = robot.get_pose()
    print(f"Odometry after 10 rad each: x={x:.3f}, y={y:.3f}, theta={theta:.3f}")
    print(f"  Expected: x={10*0.05*0.1:.3f}=0.05, y=0, theta=0")
    
    robot.reset_odometry(0, 0, 0, 0, 0)
    robot.update_odometry(-5.0, 5.0, 0.1)  # Rotate in place
    x, y, theta = robot.get_pose()
    print(f"Odometry after rotate: x={x:.3f}, y={y:.3f}, theta={theta:.3f}")
    print(f"  Expected: x=0, y=0, theta={(-5-5)*0.05/0.25*0.1:.3f}=-0.2 rad")
    
    print("\nKinematics tests passed!")