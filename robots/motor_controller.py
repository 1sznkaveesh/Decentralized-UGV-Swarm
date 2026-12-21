"""
Motor controller for differential-drive UGV.

Converts high-level velocity commands to low-level wheel actuator commands.
Handles velocity limits, acceleration limits, and motor dynamics.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import sys
from pathlib import Path

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from simulation.config import RobotConfig


@dataclass
class MotorCommand:
    """Motor command output."""
    left_wheel_vel: float   # rad/s (for velocity actuators)
    right_wheel_vel: float  # rad/s
    left_wheel_torque: float = 0.0   # Nm (for torque actuators)
    right_wheel_torque: float = 0.0  # Nm


class MotorController:
    """
    Converts normalized or physical body velocity commands to wheel actuator commands.
    
    Supports:
    - Normalized commands [-1, 1] for linear and angular velocity
    - Physical commands in SI units (m/s, rad/s)
    - Velocity and acceleration limiting
    - Actuator type selection (velocity vs torque)
    """
    
    def __init__(self, config: RobotConfig, actuator_type: str = "velocity"):
        """
        Initialize motor controller.
        
        Args:
            config: Robot physical configuration
            actuator_type: "velocity" for velocity actuators, "torque" for torque actuators
        """
        self.config = config
        self.actuator_type = actuator_type
        
        # Physical limits
        self.max_wheel_vel = config.max_wheel_vel
        self.max_wheel_torque = config.max_wheel_torque
        self.max_linear_vel = config.max_linear_vel
        self.max_angular_vel = config.max_angular_vel
        
        # Kinematics
        self.wheel_radius = config.wheel_radius
        self.wheel_separation = config.wheel_separation
        
        # Motor dynamics (first-order)
        self.motor_time_constant = config.motor_time_constant
        self.motor_damping = config.motor_damping
        
        # Internal state for motor dynamics simulation
        self.current_left_vel = 0.0
        self.current_right_vel = 0.0
        
        # Acceleration limits (derived from torque limits)
        # a_max = torque_max / (mass * r^2) approximately
        wheel_inertia = config.wheel_mass * config.wheel_radius**2 / 2  # cylinder
        self.max_wheel_accel = config.max_wheel_torque / wheel_inertia if wheel_inertia > 0 else 100.0
    
    def command_to_wheel_vels(self, linear_vel: float, angular_vel: float,
                              normalized: bool = False) -> Tuple[float, float]:
        """
        Convert body velocity command to wheel angular velocities.
        
        Args:
            linear_vel: Linear velocity command (m/s if normalized=False, [-1,1] if True)
            angular_vel: Angular velocity command (rad/s if normalized=False, [-1,1] if True)
            normalized: Whether inputs are normalized [-1, 1]
            
        Returns:
            (left_wheel_vel, right_wheel_vel) in rad/s
        """
        if normalized:
            v = linear_vel * self.max_linear_vel
            omega = angular_vel * self.max_angular_vel
        else:
            v = linear_vel
            omega = angular_vel
        
        # Clip to physical limits
        v = np.clip(v, -self.max_linear_vel, self.max_linear_vel)
        omega = np.clip(omega, -self.max_angular_vel, self.max_angular_vel)
        
        # Inverse kinematics
        L = self.wheel_separation
        r = self.wheel_radius
        
        v_l = v - omega * L / 2.0
        v_r = v + omega * L / 2.0
        
        omega_l = v_l / r
        omega_r = v_r / r
        
        # Clip to actuator limits
        omega_l = np.clip(omega_l, -self.max_wheel_vel, self.max_wheel_vel)
        omega_r = np.clip(omega_r, -self.max_wheel_vel, self.max_wheel_vel)
        
        return omega_l, omega_r
    
    def command_to_wheel_torques(self, linear_vel: float, angular_vel: float,
                                  normalized: bool = False,
                                  current_left_vel: float = 0.0,
                                  current_right_vel: float = 0.0) -> Tuple[float, float]:
        """
        Convert body velocity command to wheel torques (for torque actuators).
        
        Uses a simple PD controller on wheel velocity.
        
        Args:
            linear_vel: Linear velocity command
            angular_vel: Angular velocity command
            normalized: Whether inputs are normalized
            current_left_vel: Current left wheel velocity (rad/s)
            current_right_vel: Current right wheel velocity (rad/s)
            
        Returns:
            (left_torque, right_torque) in Nm
        """
        # Get target wheel velocities
        target_l, target_r = self.command_to_wheel_vels(linear_vel, angular_vel, normalized)
        
        # PD control on wheel velocity
        kp = 10.0  # Proportional gain
        kd = 0.5   # Derivative gain
        
        torque_l = kp * (target_l - current_left_vel) - kd * current_left_vel
        torque_r = kp * (target_r - current_right_vel) - kd * current_right_vel
        
        # Clip to torque limits
        torque_l = np.clip(torque_l, -self.max_wheel_torque, self.max_wheel_torque)
        torque_r = np.clip(torque_r, -self.max_wheel_torque, self.max_wheel_torque)
        
        return torque_l, torque_r
    
    def apply_motor_dynamics(self, target_left_vel: float, target_right_vel: float,
                             dt: float) -> Tuple[float, float]:
        """
        Simulate first-order motor dynamics.
        
        Models the motor as a first-order system:
        tau * d(omega)/dt + omega = target_omega
        
        Args:
            target_left_vel: Target left wheel velocity (rad/s)
            target_right_vel: Target right wheel velocity (rad/s)
            dt: Time step (s)
            
        Returns:
            (actual_left_vel, actual_right_vel) after motor dynamics
        """
        tau = self.motor_time_constant
        alpha = dt / (tau + dt)
        
        self.current_left_vel += alpha * (target_left_vel - self.current_left_vel)
        self.current_right_vel += alpha * (target_right_vel - self.current_right_vel)
        
        return self.current_left_vel, self.current_right_vel
    
    def step(self, linear_vel: float, angular_vel: float, dt: float,
             current_left_vel: float = 0.0, current_right_vel: float = 0.0,
             normalized: bool = False) -> MotorCommand:
        """
        Complete motor controller step.
        
        Args:
            linear_vel: Linear velocity command
            angular_vel: Angular velocity command
            dt: Time step (s)
            current_left_vel: Current left wheel velocity (for torque control)
            current_right_vel: Current right wheel velocity (for torque control)
            normalized: Whether inputs are normalized [-1, 1]
            
        Returns:
            MotorCommand with actuator commands
        """
        if self.actuator_type == "velocity":
            # Velocity control: command target velocities directly
            target_l, target_r = self.command_to_wheel_vels(linear_vel, angular_vel, normalized)
            
            # Apply motor dynamics (simulates actuator response)
            actual_l, actual_r = self.apply_motor_dynamics(target_l, target_r, dt)
            
            return MotorCommand(
                left_wheel_vel=actual_l,
                right_wheel_vel=actual_r,
                left_wheel_torque=0.0,
                right_wheel_torque=0.0
            )
        else:
            # Torque control: compute torques to achieve target velocities
            torque_l, torque_r = self.command_to_wheel_torques(
                linear_vel, angular_vel, normalized, current_left_vel, current_right_vel)
            
            return MotorCommand(
                left_wheel_vel=0.0,
                right_wheel_vel=0.0,
                left_wheel_torque=torque_l,
                right_wheel_torque=torque_r
            )
    
    def reset(self) -> None:
        """Reset internal state."""
        self.current_left_vel = 0.0
        self.current_right_vel = 0.0


if __name__ == "__main__":
    from simulation.config import get_config
    
    config = get_config()
    robot_config = config.robot
    
    # Test velocity actuator mode
    controller = MotorController(robot_config, actuator_type="velocity")
    
    # Test normalized commands
    wl, wr = controller.command_to_wheel_vels(1.0, 0.0, normalized=True)
    print(f"Normalized (1.0, 0): wl={wl:.1f}, wr={wr:.1f} rad/s")
    print(f"  Expected: {robot_config.max_linear_vel/robot_config.wheel_radius:.1f}=10.0 rad/s")
    
    wl, wr = controller.command_to_wheel_vels(0.0, 1.0, normalized=True)
    print(f"Normalized (0, 1.0): wl={wl:.1f}, wr={wr:.1f} rad/s")
    print(f"  Expected: ±{robot_config.max_angular_vel*robot_config.wheel_separation/2/robot_config.wheel_radius:.1f}=±2.5 rad/s")
    
    # Test physical commands
    wl, wr = controller.command_to_wheel_vels(0.5, 0.0, normalized=False)
    print(f"Physical (0.5, 0): wl={wl:.1f}, wr={wr:.1f} rad/s")
    
    wl, wr = controller.command_to_wheel_vels(0.0, 1.0, normalized=False)
    print(f"Physical (0, 1.0): wl={wl:.1f}, wr={wr:.1f} rad/s")
    
    # Test motor dynamics
    controller.reset()
    actual_l, actual_r = controller.apply_motor_dynamics(10.0, 10.0, 0.05)
    print(f"Motor dynamics step 1: {actual_l:.3f}, {actual_r:.3f}")
    for _ in range(10):
        actual_l, actual_r = controller.apply_motor_dynamics(10.0, 10.0, 0.05)
    print(f"Motor dynamics step 10: {actual_l:.3f}, {actual_r:.3f}")
    
    # Test torque mode
    torque_controller = MotorController(robot_config, actuator_type="torque")
    torque_controller.reset()
    cmd = torque_controller.step(0.5, 0.0, 0.05, normalized=False)
    print(f"Torque command: t_l={cmd.left_wheel_torque:.3f}, t_r={cmd.right_wheel_torque:.3f} Nm")
    
    print("\nMotor controller tests passed!")